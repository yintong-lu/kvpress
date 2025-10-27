#!/usr/bin/env python3
"""
Performance Evaluation Script for KV Cache Compression Methods

This script measures the throughput and latency impact of different KV cache 
compression methods (presses) on language models.

Key Metrics:
- Throughput: tokens/second during generation
- Latency: time to first token, time per token
- Memory: peak memory usage
- Compression: actual compression ratio achieved

Usage:
    python evaluate_perf.py --model /path/to/model --press_name expected_attention --compression_ratio 0.5
"""

import json
import logging
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import torch
from fire import Fire
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline as hf_pipeline

# Add kvpress to path
sys.path.insert(0, str(Path(__file__).parent.parent))

# Apply cache compatibility patch for DeepSeek V3
try:
    from cache_compatibility_patch import apply_patch
    apply_patch()
except ImportError:
    pass  # Patch not critical, continue without it

from kvpress import (
    ExpectedAttentionPress,
    KnormPress,
    ObservedAttentionPress,
    SnapKVPress,
    StreamingLLMPress,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


@dataclass
class PerfConfig:
    """Configuration for performance evaluation."""
    
    # Model settings
    model: str = "meta-llama/Llama-2-7b-hf"
    device: str = "cuda"
    torch_dtype: str = "auto"
    attn_implementation: Optional[str] = None
    
    # Press settings
    press_name: Optional[str] = None  # None = no compression baseline
    compression_ratio: float = 0.5
    
    # Test settings
    context_lengths: list[int] = field(default_factory=lambda: [1024, 2048, 4096])
    num_questions: int = 10  # Number of questions to generate per context
    max_new_tokens: int = 128
    num_warmup: int = 2  # Warmup runs
    num_iterations: int = 5  # Actual measurement runs
    
    # Output
    output_dir: str = "./perf_results"
    
    # Advanced
    force_num_layers: Optional[int] = None  # For testing pruned models
    
    def save_config(self, filepath: Path):
        """Save configuration to YAML file."""
        import yaml
        with open(filepath, "w") as f:
            yaml.dump(asdict(self), f, default_flow_style=False)


class PerformanceEvaluator:
    """Evaluates performance of KV cache compression methods."""
    
    def __init__(self, config: PerfConfig):
        self.config = config
        self.device = torch.device(config.device)
        self.results = {
            "config": asdict(config),
            "measurements": [],
        }
        
        # Memory tracking
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        elif self.config.device == "hpu":
            # HPU memory tracking if available
            try:
                import habana_frameworks.torch.core as htcore
                htcore.mark_step()
            except ImportError:
                pass
    
    def setup_model(self):
        """Load model and tokenizer."""
        logger.info(f"Loading model: {self.config.model}")
        
        model_kwargs = {
            "torch_dtype": self.config.torch_dtype,
        }
        if self.config.attn_implementation:
            model_kwargs["attn_implementation"] = self.config.attn_implementation
        
        # Handle device mapping
        if self.config.device == "auto":
            model_kwargs["device_map"] = "auto"
        
        # Handle layer pruning for testing
        if self.config.force_num_layers is not None:
            from transformers import AutoConfig
            config = AutoConfig.from_pretrained(self.config.model, trust_remote_code=True)
            original_layers = config.num_hidden_layers
            config.num_hidden_layers = self.config.force_num_layers
            logger.info(f"🔪 Forcing model to {self.config.force_num_layers} layers (original: {original_layers})")
            
            self.model = AutoModelForCausalLM.from_pretrained(
                self.config.model,
                config=config,
                **model_kwargs,
                trust_remote_code=True,
            )
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.config.model,
                **model_kwargs,
                trust_remote_code=True,
            )
        
        # Move to device if not auto
        if self.config.device not in ["auto"]:
            if self.config.device == "hpu":
                self.model = self.model.to("hpu")
            else:
                self.model = self.model.to(self.device)
        
        # Debug prints
        print(f"lyt_debug Model device after setup: {next(self.model.parameters()).device}")
        print(f"lyt_debug Model dtype: {next(self.model.parameters()).dtype}")
        
        self.model.eval()
        
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config.model,
            trust_remote_code=True,
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        logger.info(f"✅ Model loaded successfully")
    
    def setup_press(self):
        """Initialize the compression method."""
        if self.config.press_name is None:
            logger.info("No press specified - running baseline (no compression)")
            self.press = None
            return
        
        press_map = {
            "expected_attention": ExpectedAttentionPress,
            "knorm": KnormPress,
            "observed_attention": ObservedAttentionPress,
            "snapkv": SnapKVPress,
            "streaming_llm": StreamingLLMPress,
        }
        
        if self.config.press_name not in press_map:
            raise ValueError(f"Unknown press: {self.config.press_name}")
        
        press_class = press_map[self.config.press_name]
        self.press = press_class(compression_ratio=self.config.compression_ratio)
        
        logger.info(f"✅ Press '{self.config.press_name}' initialized with compression_ratio={self.config.compression_ratio}")
    
    def generate_test_data(self, context_length: int):
        """Generate synthetic test data for a given context length."""
        # Simple repeating pattern for consistent results
        text = "The quick brown fox jumps over the lazy dog. " * (context_length // 10)
        
        # Tokenize and truncate to exact length
        tokens = self.tokenizer.encode(text, add_special_tokens=True)
        tokens = tokens[:context_length]
        
        # Create tensors on CPU first, then move to device
        context_ids = torch.tensor([tokens])
        if self.config.device == "hpu":
            context_ids = context_ids.to("hpu")
        else:
            context_ids = context_ids.to(self.device)
        
        # Generate a simple question
        question = "What is the main subject of the text above?"
        question_ids = self.tokenizer.encode(question, add_special_tokens=False)
        
        # Create tensors on CPU first, then move to device
        question_ids = torch.tensor([question_ids])
        if self.config.device == "hpu":
            question_ids = question_ids.to("hpu")
        else:
            question_ids = question_ids.to(self.device)
        
        # Debug prints
        print(f"lyt_debug context_ids device: {context_ids.device}, dtype: {context_ids.dtype}")
        print(f"lyt_debug question_ids device: {question_ids.device}, dtype: {question_ids.dtype}")
        print(f"lyt_debug context_ids shape: {context_ids.shape}")
        print(f"lyt_debug question_ids shape: {question_ids.shape}")
        
        return context_ids, question_ids
    
    def measure_generation(self, context_ids: torch.Tensor, question_ids: torch.Tensor):
        """Measure generation performance for a single run."""
        from transformers import DynamicCache
        
        # Debug prints
        print(f"lyt_debug measure_generation: context_ids device: {context_ids.device}, dtype: {context_ids.dtype}")
        print(f"lyt_debug measure_generation: question_ids device: {question_ids.device}, dtype: {question_ids.dtype}")
        print(f"lyt_debug measure_generation: model device: {next(self.model.parameters()).device}")
        
        cache = DynamicCache()
        
        # Measure prefill time
        prefill_start = time.perf_counter()
        
        print(f"lyt_debug About to call model.model with context_ids shape: {context_ids.shape}")
        
        if self.press is not None:
            with self.press(self.model):
                with torch.inference_mode():
                    self.model.model(
                        input_ids=context_ids,
                        past_key_values=cache,
                        use_cache=True,
                    )
        else:
            with torch.inference_mode():
                self.model.model(
                    input_ids=context_ids,
                    past_key_values=cache,
                    use_cache=True,
                )
        
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        elif self.device.type == "hpu":
            # HPU synchronization if available
            try:
                import habana_frameworks.torch.core as htcore
                htcore.mark_step()
            except ImportError:
                pass
        
        prefill_time = time.perf_counter() - prefill_start
        
        # Get compressed cache length
        cache_length = cache.get_seq_length() if hasattr(cache, 'get_seq_length') else len(cache[0][0][0])
        actual_compression = 1.0 - (cache_length / context_ids.shape[1]) if context_ids.shape[1] > 0 else 0.0
        
        # Measure generation time (token by token)
        position_ids = torch.arange(
            context_ids.shape[1],
            context_ids.shape[1] + question_ids.shape[1]
        ).unsqueeze(0)
        
        # Move to device
        if self.config.device == "hpu":
            position_ids = position_ids.to("hpu")
        else:
            position_ids = position_ids.to(self.device)
        
        generation_start = time.perf_counter()
        
        with torch.inference_mode():
            # First token
            outputs = self.model(
                input_ids=question_ids,
                past_key_values=cache,
                position_ids=position_ids,
                use_cache=True,
            )
        
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        elif self.device.type == "hpu":
            # HPU synchronization if available
            try:
                import habana_frameworks.torch.core as htcore
                htcore.mark_step()
            except ImportError:
                pass
        
        first_token_time = time.perf_counter() - generation_start
        
        # Continue generation
        generated_ids = [outputs.logits[0, -1].argmax()]
        position_ids = position_ids[:, -1:] + 1
        
        token_times = []
        for i in range(self.config.max_new_tokens - 1):
            token_start = time.perf_counter()
            
            with torch.inference_mode():
                outputs = self.model(
                    input_ids=generated_ids[-1].unsqueeze(0).unsqueeze(0),
                    past_key_values=cache,
                    position_ids=position_ids + i,
                    use_cache=True,
                )
            
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            elif self.device.type == "hpu":
                # HPU synchronization if available
                try:
                    import habana_frameworks.torch.core as htcore
                    htcore.mark_step()
                except ImportError:
                    pass
            
            token_time = time.perf_counter() - token_start
            token_times.append(token_time)
            
            new_id = outputs.logits[0, -1].argmax()
            generated_ids.append(new_id)
            
            # Stop at EOS
            if new_id.item() == self.tokenizer.eos_token_id:
                break
        
        total_generation_time = time.perf_counter() - generation_start
        
        # Get memory stats
        if torch.cuda.is_available():
            peak_memory_mb = torch.cuda.max_memory_allocated() / 1024 / 1024
        elif self.device.type == "hpu":
            # HPU memory stats if available
            try:
                import habana_frameworks.torch.core as htcore
                peak_memory_mb = htcore.hpu_memory_allocated() / 1024 / 1024
            except (ImportError, AttributeError):
                peak_memory_mb = 0
        else:
            peak_memory_mb = 0
        
        return {
            "prefill_time": prefill_time,
            "first_token_time": first_token_time,
            "total_generation_time": total_generation_time,
            "tokens_generated": len(generated_ids),
            "avg_token_time": sum(token_times) / len(token_times) if token_times else 0,
            "throughput_tokens_per_sec": len(generated_ids) / total_generation_time if total_generation_time > 0 else 0,
            "cache_length": cache_length,
            "actual_compression_ratio": actual_compression,
            "peak_memory_mb": peak_memory_mb,
        }
    
    def run_benchmark(self):
        """Run the complete benchmark suite."""
        logger.info("Starting performance benchmark...")
        
        for context_length in self.config.context_lengths:
            logger.info(f"\n{'='*60}")
            logger.info(f"Testing context length: {context_length}")
            logger.info(f"{'='*60}")
            
            # Generate test data
            context_ids, question_ids = self.generate_test_data(context_length)
            
            # Warmup runs
            logger.info(f"Running {self.config.num_warmup} warmup iterations...")
            for i in range(self.config.num_warmup):
                _ = self.measure_generation(context_ids, question_ids)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                elif self.device.type == "hpu":
                    # HPU memory cleanup if available
                    try:
                        import habana_frameworks.torch.core as htcore
                        htcore.mark_step()
                    except ImportError:
                        pass
            
            # Actual measurements
            logger.info(f"Running {self.config.num_iterations} measurement iterations...")
            measurements = []
            for i in range(self.config.num_iterations):
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                elif self.device.type == "hpu":
                    # HPU memory tracking if available
                    try:
                        import habana_frameworks.torch.core as htcore
                        htcore.mark_step()
                    except ImportError:
                        pass
                
                result = self.measure_generation(context_ids, question_ids)
                measurements.append(result)
                
                logger.info(
                    f"  Iter {i+1}/{self.config.num_iterations}: "
                    f"throughput={result['throughput_tokens_per_sec']:.2f} tok/s, "
                    f"first_token={result['first_token_time']*1000:.1f}ms, "
                    f"avg_token={result['avg_token_time']*1000:.1f}ms"
                )
                
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                elif self.device.type == "hpu":
                    # HPU memory cleanup if available
                    try:
                        import habana_frameworks.torch.core as htcore
                        htcore.mark_step()
                    except ImportError:
                        pass
            
            # Compute statistics
            avg_result = {
                key: sum(m[key] for m in measurements) / len(measurements)
                for key in measurements[0].keys()
            }
            
            self.results["measurements"].append({
                "context_length": context_length,
                "num_iterations": self.config.num_iterations,
                "avg": avg_result,
                "all_runs": measurements,
            })
            
            logger.info(f"\n📊 Summary for context_length={context_length}:")
            logger.info(f"  Throughput: {avg_result['throughput_tokens_per_sec']:.2f} tokens/sec")
            logger.info(f"  First token latency: {avg_result['first_token_time']*1000:.1f} ms")
            logger.info(f"  Avg token latency: {avg_result['avg_token_time']*1000:.1f} ms")
            logger.info(f"  Prefill time: {avg_result['prefill_time']*1000:.1f} ms")
            logger.info(f"  Actual compression: {avg_result['actual_compression_ratio']*100:.1f}%")
            logger.info(f"  Peak memory: {avg_result['peak_memory_mb']:.1f} MB")
    
    def save_results(self):
        """Save results to JSON file."""
        output_dir = Path(self.config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Generate filename
        model_name = Path(self.config.model).name
        press_name = self.config.press_name or "baseline"
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        
        filename = f"perf_{model_name}_{press_name}_cr{self.config.compression_ratio}_{timestamp}.json"
        filepath = output_dir / filename
        
        with open(filepath, "w") as f:
            json.dump(self.results, f, indent=2)
        
        logger.info(f"\n✅ Results saved to: {filepath}")
        
        # Also save config
        config_filepath = output_dir / f"config_{timestamp}.yaml"
        self.config.save_config(config_filepath)
        logger.info(f"✅ Config saved to: {config_filepath}")
        
        return filepath


def main(
    model: str = "meta-llama/Llama-2-7b-hf",
    device: str = "cuda",
    press_name: Optional[str] = None,
    compression_ratio: float = 0.5,
    context_lengths: str = "1024,2048,4096",
    max_new_tokens: int = 128,
    num_iterations: int = 5,
    output_dir: str = "./perf_results",
    force_num_layers: Optional[int] = None,
):
    """
    Run performance evaluation for KV cache compression.
    
    Args:
        model: Path or name of the model to evaluate
        device: Device to run on (cuda, cpu, hpu, auto)
        press_name: Compression method (expected_attention, knorm, snapkv, etc.)
        compression_ratio: Target compression ratio (0.0-1.0)
        context_lengths: Comma-separated list of context lengths to test
        max_new_tokens: Maximum tokens to generate per test
        num_iterations: Number of iterations for averaging
        output_dir: Directory to save results
        force_num_layers: Force model to use N layers (for testing)
    """
    # Parse context lengths
    if isinstance(context_lengths, str):
        ctx_lengths = [int(x.strip()) for x in context_lengths.split(",")]
    elif isinstance(context_lengths, (list, tuple)):
        ctx_lengths = [int(x) for x in context_lengths]
    else:
        raise ValueError(f"context_lengths must be string, list, or tuple, got {type(context_lengths)}")
    
    config = PerfConfig(
        model=model,
        device=device,
        press_name=press_name,
        compression_ratio=compression_ratio,
        context_lengths=ctx_lengths,
        max_new_tokens=max_new_tokens,
        num_iterations=num_iterations,
        output_dir=output_dir,
        force_num_layers=force_num_layers,
    )
    
    logger.info("Performance Evaluation Configuration:")
    logger.info(f"  Model: {config.model}")
    logger.info(f"  Device: {config.device}")
    logger.info(f"  Press: {config.press_name or 'None (baseline)'}")
    logger.info(f"  Compression Ratio: {config.compression_ratio}")
    logger.info(f"  Context Lengths: {config.context_lengths}")
    logger.info(f"  Max New Tokens: {config.max_new_tokens}")
    logger.info(f"  Iterations: {config.num_iterations}")
    if config.force_num_layers:
        logger.info(f"  Forced Layers: {config.force_num_layers}")
    
    evaluator = PerformanceEvaluator(config)
    evaluator.setup_model()
    evaluator.setup_press()
    evaluator.run_benchmark()
    results_file = evaluator.save_results()
    
    logger.info(f"\n🎉 Performance evaluation completed!")
    logger.info(f"Results saved to: {results_file}")


if __name__ == "__main__":
    Fire(main)

