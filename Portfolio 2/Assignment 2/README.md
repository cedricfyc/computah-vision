# Compression Methods Distribution

I recommend testing 15 configurations. This gives enough experimental coverage to compare individual compression techniques, compression intensity, and combined approaches. The trained ResNet model and the training/validation/testing dataset are available from the professor and Kaggle at [EuroSat Dataset
](https://www.kaggle.com/datasets/apollo2506/eurosat-dataset/data).

The goal of this MD file is to distribute the task of compressing the model amongst teammembers for simulataneous work (given that each can have a separate computing instance running).

More details if needed can be found at [Clanker Output](https://chatgpt.com/share/6b0c7b7a-63b0-83eb-b5c9-b3cd284f812d)

---

## Priority List

This is the top priority in terms of testing different compression algorithms. These were selected from the next table of 15 configurations that would require testing.

| Priority | Configuration | Why                              |
|----------|---------------|----------------------------------|
| 1        | C0            | Essential baseline               |
| 2        | C2            | Moderate pruning reference       |
| 3        | C4            | Aggressive pruning comparison    |
| 4        | C6            | FP16 memory reduction            |
| 5        | C8            | INT8 quantization                |
| 6        | C12           | Combined pruning and quantization|
| 7        | C10           | Distillation effectiveness       |
| 8        | C14           | Compact student deployment model |


---

## Compression Techniques List

The compression techniques, individually and in combination are listed in the table below:

| ID  | Compression technique       | Configuration                              | Purpose                         |
|-----|-----------------------------|--------------------------------------------|---------------------------------|
| C0  | Baseline                    | Original ResNet, FP32                      | Reference model                 |
| C1  | Pruning                     | 10% structured channel pruning             | Mild pruning                    |
| C2  | Pruning                     | 20% structured channel pruning             | Moderate pruning                |
| C3  | Pruning                     | 30% structured channel pruning             | Medium-high pruning             |
| C4  | Pruning                     | 40% structured channel pruning             | Aggressive pruning              |
| C5  | Pruning                     | 50% structured channel pruning             | Very aggressive pruning         |
| C6  | Quantization                 | FP16                                       | Reduced numerical precision     |
| C7  | Quantization                 | INT8 dynamic quantization                  | Evaluate dynamic quantization   |
| C8  | Quantization                 | INT8 static quantization                   | Evaluate calibrated quantization|
| C9  | Knowledge distillation      | ResNet18 student, trained from scratch     | Smaller architecture baseline   |
| C10 | Knowledge distillation      | ResNet18 student, distilled from ResNet teacher | Knowledge transfer          |
| C11 | Pruning + quantization      | 10% pruning + INT8 static                  | Mild combined compression       |
| C12 | Pruning + quantization      | 20% pruning + INT8 static                  | Moderate combined compression   |
| C13 | Pruning + quantization      | 30% pruning + INT8 static                  | Strong combined compression     |
| C14 | Distillation + quantization | ResNet18 student + INT8 static             | Compact deployment model        |
| C15 | Pruning + distillation      | Distilled ResNet18 + 20% pruning           | Architecture and channel reduction |

---

## Constant Parameters

Keeping experimental parameters consistent ensures fair comparison between compression techniques. Otherwise, observed performance differences may come from changes in training or evaluation conditions rather than compression itself.


| Parameter                       | Recommended setting                  |
|---------------------------------|--------------------------------------|
| Dataset                         | Same dataset and split for every model |
| Input resolution                | Same as original ResNet              |
| Optimizer                       | SGD                                  |
| Momentum                        | 0.9                                  |
| Weight decay                    | 0.0001                               |
| Pruning fine-tuning LR          | 0.001                                |
| Fine-tuning epochs              | 10–20                                |
| Distillation temperature        | 4                                    |
| Distillation alpha              | 0.5                                  |
| Quantization calibration samples| 500–1000 representative samples      |
| Random seed                     | 42                                   |
| Evaluation batch size           | 1 and 32                             |
| Evaluation dataset              | Same held-out test set               |


---

## Evaluation Metrics

The following metrics will be used to measure the performance of the different models. They help compare different aspects for the third task of assignment 2.

| Category          | Metric                  | Unit             |
|-------------------|-------------------------|------------------|
| Classification    | Accuracy                | %                |
| Classification    | Macro-F1                | %                |
| Classification    | Validation/test loss    | Scalar           |
| Model complexity | Parameters              | Millions         |
| Model complexity | FLOPs / MACs            | G / M            |
| Storage           | Serialized model size   | MB               |
| Runtime            | Inference latency       | ms               |
| Runtime            | Throughput              | Images/second    |
| Memory             | Peak inference RAM      | MB               |

The following metrics may also be considered in order to solve task 3:

|          Additional metric         	|        Unit        	|                                Why it matters                               	|
|:----------------------------------:	|:------------------:	|:---------------------------------------------------------------------------:	|
| Peak process RAM                   	| MB                 	| Measures total memory consumed during inference, including runtime overhead 	|
| Peak accelerator memory            	| MB                 	| Measures GPU/NPU memory consumption, if applicable                          	|
| Model storage after export         	| MB                 	| Measures actual deployment artifact size, not training checkpoint size      	|
| Supported numerical precision      	| FP32 / FP16 / INT8 	| Determines whether hardware efficiently executes model precision            	|
| Actual inference latency (batch 1) 	| ms                 	| Determines whether single-image inference meets 50 ms target                	|
| P95 inference latency              	| ms                 	| Measures slower inference cases and latency consistency                     	|
| Warm-up latency                    	| ms                 	| Helps distinguish initial runtime overhead from steady-state performance    	|
| Hardware utilization               	| %                  	| Helps identify whether compute resources are being efficiently used         	|
| Model loading time                 	| seconds            	| Indicates deployment initialization overhead                                	|


---

## Experiment Tracking Table

This table will be used to track the performance of the given compressed models. Every compressed model must be evaluated on exactly same held-out test dataset as original ResNet model.


| ID                                       | Accuracy (%) | Macro-F1 (%) | Parameters (M) | Model Size (MB) | FLOPs (G) | Latency B=1 (ms) | Throughput B=1 (img/s) | Peak RAM (MB) | Peak Accelerator Memory (MB) | Precision               |
| ---------------------------------------- | ------------ | ------------ | -------------- | --------------- | --------- | ---------------- | ---------------------- | ------------- | ---------------------------- | ----------------------- |
| resnet18                                 | 98.44        | 98.40        | 11.182         | 42.84           | 3.63      | 41.505           | 23.9                   | 550           | N/A (CPU)                    | FP32                    |
| C1                                       | —            | —            | —              | —               | —         | —                | —                      | —             | —                            | —                       |                      |
| C3                                       | —            | —            | —              | —               | —         | —                | —                      | —             | —                            | —                       |
| C4                                       | —            | —            | —              | —               | —         | —                | —                      | —             | —                            | —                       |
| C5                                       | —            | —            | —              | —               | —         | —                | —                      | —             | —                            | —                       |
| C6                                       | —            | —            | —              | —               | —         | —                | —                      | —             | —                            | FP16                    |
| C7                                       | —            | —            | —              | —               | —         | —                | —                      | —             | —                            | INT8                    |
| C9                                       | —            | —            | —              | —               | —         | —                | —                      | —             | —                            | FP32                    |
| C11                                      | —            | —            | —              | —               | —         | —                | —                      | —             | —                            | INT8                    |
| C12                                      | —            | —            | —              | —               | —         | —                | —                      | —             | —                            | INT8                    |
| C13                                      | —            | —            | —              | —               | —         | —                | —                      | —             | —                            | INT8                    |
| C15                                      | —            | —            | —              | —               | —         | —                | —                      | —             | —                            | FP32                    |
| mobilenet_v3_small_distilled             | 98.62        | 98.59        | 1.528          | 6.30            | 0.11      | 9.499            | 102.3                  | 418           | N/A (CPU)                    | FP32                    |
| shufflenet_v2_x0_5_distilled             | 98.15        | 98.11        | 0.352          | 1.84            | 0.08      | 8.425            | 116.9                  | 418           | N/A (CPU)                    | FP32                    |
| squeezenet1_1_distilled                  | 97.78        | 97.72        | 0.728          | 2.92            | 0.785     | 9.040            | 109.4                  | 418           | N/A (CPU)                    | FP32                    |
| mobilenet_v3_small_distilled_INT8_static | 11.78        | 4.84         | 1.528          | 2.07            | 0.11      | 4.262            | 229.4                  | 419           | N/A (CPU)                    | INT8 (static PTQ, W8A8) |
| shufflenet_v2_x0_5_distilled_INT8_static | 95.09        | 94.97        | 0.352          | 0.76            | 0.08      | 5.305            | 181.9                  | 419           | N/A (CPU)                    | INT8 (static PTQ, W8A8) |
| squeezenet1_1_distilled_INT8_static      | 95.70        | 95.67        | 0.728          | 0.90            | 0.785     | 4.173            | 236.4                  | 419           | N/A (CPU)                    | INT8 (static PTQ, W8A8) |
| resnet18_spruned20_ft                    | 98.44        | 98.41        | 8.99           | 34.48           | 2.95      | 28.7             | 34.2                   | 551.3         | N/A (CPU)                    | FP32                    |

---


