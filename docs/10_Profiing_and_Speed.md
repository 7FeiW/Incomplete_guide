# Profiling and Performance

> *I feel the need—the need* for *speed*!

<!-- TODO: Verify the wording and source of this quotation before attributing it. -->

Available compute limits most computational research: how many inputs you can
process, how many configurations you can try, how many predictions you can make,
and how large a model you can train and evaluate. Larger experiments usually
increase the chance of impressive results and higher-impact publications. When
you repeat a computation thousands to millions of times, efficiency improvements
greatly reduce total computation time. Computing researchers and domain experts
often overlook these gains.

Performance matters for several reasons:

* Faster code conserves compute resources, enabling more extensive experiments within the same infrastructure, so you can increase the sample size, try more parameter settings, or use more complex models without extra hardware.
* Faster experiments let you test and refine models or setups more frequently,
  which can lead to quicker insights and higher-quality results.
* While code that runs on a small dataset may seem fine, this doesn't guarantee it will perform similarly on larger datasets or models. Optimized code scales better, avoiding bottlenecks that might arise at larger scales.
* Many computational resources are charged by usage time. Speeding up code reduces runtime, which can cut costs and free up funding or resources for other research needs.
* Efficient code can make it easier for others to replicate your work without
  access to high-end resources, supporting collaboration and openness.

<!-- TODO: Support the opening claims linking compute scale to publication impact and optimization to higher-quality results; specify their scope and evidence. -->

## Python Performance

> Life is short, I use Python.

<!-- TODO: Verify the wording and source of this quotation. -->

Python is convenient. It is easy to use, but it is very slow. Python's nature as an interpreted language affects its speed compared to compiled languages like C/C++ and Java. Without optimized libraries, Python's execution is typically slower because each line is translated to machine code in real time, rather than ahead of time as with compiled languages. In many projects, using the right libraries like `numpy`, `pandas`, or `scipy` is essential because these libraries wrap optimized C/C++ code. By offloading performance-critical tasks to these libraries, you can achieve significant speed-ups.

<!-- TODO: Verify the Python execution-model explanation against authoritative documentation, distinguishing implementations and execution stages. -->

This [programming-language speed comparison](https://github.com/niklas-heer/speed-comparison?tab=readme-ov-file)
reports that **Python is about 2x slower than Java and up to 10x slower than
C/C++ in benchmarks that do not use these optimized libraries**. Libraries backed
by optimized C/C++ code can narrow this performance gap, letting Python serve as
a high-level "glue language" while compiled code handles performance-critical
work.

<!-- TODO: Verify the linked benchmark's 2x and 10x comparisons, including workloads, language implementations, versions, and hardware. -->

In addition to raw Python speed, Python's **Global Interpreter Lock (GIL)** could also have a huge negative effect on code performance. GIL is a lock (a mutex in CS terms) that allows only one thread to take control of the Python interpreter. This is a solution to ensure memory safety. However, GIL can create a bottleneck in CPU-bound and multi-threaded code. Use multi-processing (<https://docs.python.org/3/library/multiprocessing.html>) instead of multi-threading in Python implementation to bypass this limitation. However, keep in mind that multi-processing needs more resources and is harder to share data between each process.

<!-- TODO: Establish the implementation, version, and build scope of the GIL guidance, including when multiprocessing is appropriate. -->

## Profile Before Optimizing

> There is no silver bullet.

Understand the task and identify its bottlenecks before choosing an
optimization. Match the solution to the measured problem.

## Algorithmic Efficiency

<!-- TODO: Add guidance and examples for evaluating algorithmic efficiency. -->

## Hardware Efficiency

Hardware limitations bound your program's performance. Fully using the hardware
does not necessarily mean your method is optimal.

1. **CPU-Bound:**

   - **Definition:** A process is said to be CPU-bound when its performance is limited primarily by the speed of the CPU. The code spends most of its time processing data rather than waiting for other resources, like I/O or memory.
   - **Symptoms:** High CPU usage and low idle times, with minimal usage of other resources.
   - **Optimization Focus:**
     - Parallelize tasks to use multiple cores or processors (e.g., using multi-threading or multi-processing).
     - Optimize algorithms and data structures to reduce the number of operations.
     - Use optimized libraries (e.g., NumPy, SciPy for numerical computations).
     - Profile to identify hotspots and optimize those specific sections of the code.
2. **GPU-Bound:**

   - **Definition:** A process is GPU-bound when its performance is limited by the GPU's ability to process data, especially in tasks like machine learning, deep learning, or data-intensive computations.
   - **Symptoms:** High GPU usage and long waiting times for GPU tasks to complete. You may see a heavy workload on the GPU but the CPU is underutilized.
   - **Optimization Focus:**
     - Optimize GPU utilization by maximizing parallelism and using batch processing for tasks like training neural networks.
     - Ensure that the GPU is being used effectively by offloading computations that can benefit from parallel processing.
     - Use specialized libraries like TensorFlow, PyTorch, or CuPy, which use GPU acceleration.
     - Profile GPU usage (e.g., with `nvidia-smi` or libraries like `GPUtil`) to check if the GPU is bottlenecking any part of the computation.
3. **Memory-Bound:**

   - **Definition:** A process is memory-bound when its performance is limited by the speed of memory, including RAM, cache, or GPU memory. The system is spending too much time waiting for data to be read from or written to memory.
   - **Symptoms:** High memory usage, frequent paging (moving data between RAM and disk), and slow performance due to memory constraints. This often happens when large datasets or high-resolution data are involved.
   - **Optimization Focus:**
     - Optimize data structures to minimize memory usage.
     - Use memory-mapped files or streams to process large datasets without loading everything into memory.
     - Offload computations to external storage or distributed systems (e.g., using Dask or Hadoop for parallelized processing).
     - Use algorithms that process data in smaller chunks (batch processing or windowing techniques).
     - Profile memory usage (e.g., using Python's `memory_profiler` or `psutil` libraries) to identify areas where memory use can be reduced.

Profiling Tools:

To assess whether your code is CPU-bound, GPU-bound, or memory-bound, you can use various profiling tools:

- **CPU Profiling:** Use `cProfile`, `line_profiler`, or `Py-Spy` to profile CPU performance.
- **GPU Profiling:** For GPU-related tasks, use `nvidia-smi`, `nvprof`, or TensorFlow/PyTorch profiling tools.
- **Memory Profiling:** Use `memory_profiler`, `objgraph`, or `psutil` to analyze memory consumption.

## Machine Learning Performance

1. **Hardware Usage**: Fast hardware is only useful if programs can fully use it.
   A more capable GPU does not directly translate to faster execution. Check GPU
   and CPU usage during training and evaluation when investigating performance.
2. **Dataloader**: The dataloader reads data from drives and loads it into system
   and GPU memory. It is a common bottleneck in GPU-accelerated machine learning:
   a slow dataloader can leave the GPU waiting for transfers from storage or
   system RAM to GPU memory.
3. **Know Your Hardware**: Match hardware capabilities to your task. Some CPUs
   have faster AVX2 or AVX512 support, and some newer GPUs support TF32 and BF16.
   If your program can use these capabilities, it will run 2x to 100x faster on
   the appropriate hardware.
4. **Evaluation Code**: Evaluation can also be a bottleneck, although this is
   less common. Evaluation after each training epoch can take substantial time.
   Monitor only necessary metrics during training, then perform full evaluation
   after training finishes.

<!-- TODO: Support the claimed 2x to 100x hardware speedups with bounded benchmarks, including workloads, precision, hardware, and comparison baselines. -->

## What to Ask an LLM Agent

Avoid: "Make this go fast."

Ask instead:

```text
Inspect this training or evaluation workflow and identify measured or plausible
bottlenecks. Check batched loss and batched computation, unnecessary CPU-GPU
synchronization, data-loader throughput and worker settings, host-to-device
transfers, per-step logging or extra metrics, and evaluation frequency. Propose
a ranked measurement plan and minimal candidate changes, including the metric
and comparison needed to evaluate each one. Preserve numerical behavior; do not
edit code or claim a speedup without benchmark evidence.
```
