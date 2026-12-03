# Student Models
|     Candidate     	| Parameters (approx.) 	|            Purpose           	|
|:-----------------:	|:--------------------:	|:----------------------------:	|
| MobileNetV3-Small 	| 2.54M                	| Balanced lightweight student 	| 
| ShuffleNetV2 x0.5 	| 1.4M                 	| Extreme lightweight student  	|
| SqueezeNet 1.1    	| 1.24M                	| Small storage footprint      	|
---


# Instructions

## Step 1 — Establish baseline

Evaluate existing ResNet-18 on original test set. Record accuracy, macro F1, model size and latency.

## Step 2 — Train three students

Train MobileNetV3-Small, ShuffleNetV2 x0.5 and SqueezeNet 1.1 using same training split.

## Step 3 — Apply knowledge distillation

Distil ResNet-18 knowledge into each architecture.

## Step 4 — Compare validation performance

Select promising candidates using validation accuracy, macro F1 and model size.

## Step 5 — Final test evaluation

Evaluate selected models on test set. Do not use test results to tune hyperparameters.

## Step 6 — Benchmark deployment

Measure latency and memory consumption on intended hardware.

[More Insights into Distillation](https://chatgpt.com/share/6b0e9bf2-fe34-83eb-a503-1efba20ee724)