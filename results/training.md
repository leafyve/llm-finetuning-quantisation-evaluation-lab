# Training runs

| Method | Trainable | Total | Wall s | Peak MiB | Epoch validation losses |
| --- | --- | --- | --- | --- | --- |
| BF16 LoRA | 540672 | 494573440 | 250.05 | 1136.8 | 0.03501, 0.00543, 0.00493 |
| NF4 QLoRA | 540672 | 494573440 | 140.55 | 642.7 | 0.01188, 0.00533, 0.00453 |

![Training and validation loss by optimiser step](loss.png)

Training points are logged interval means. Validation is teacher-forced on the entire validation split at each epoch. Wall time covers Trainer.train including validation and checkpointing. Peak covers allocated CUDA tensors during training. Model loading and final export are separate.
