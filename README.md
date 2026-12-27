# Graph pretraining and prompt learning

Research code for graph representation learning on citation networks. The scripts use PyTorch and PyTorch Geometric, with CiteSeer selected in the current configuration.

## Follow the experiment

| Stage | Code | What to look for |
| --- | --- | --- |
| Graph encoder | [gcn.py](gcn.py) and [readout.py](readout.py) | Graph convolutions, projection layers and graph-level summaries |
| Pretraining | [pre_train.py](pre_train.py) and [Discriminator.py](Discriminator.py) | Structural weights, the contrastive objective and the training loop |
| Prompt learning | [prompt_layer.py](prompt_layer.py) and [prompt.py](prompt.py) | Graph prompts, pseudo-label selection and fine-tuning |

The repository also contains a [saved loss curve](epoch_loss.png) and [earlier experiments](论文代码/).

## Before running the scripts

- Check `train_config` in both scripts. The defaults select GPU 0 and include paths from the original development machine.
- Match the checkpoint layout before fine-tuning. The pretraining script saves `best_model.pt`, while `prompt.py` expects separate model files under `../ourdumps/`.
- Importing `prompt.py` starts `fine_tune()`. Read the configuration first and load only checkpoints from a trusted source.

This is an experimental code archive. The repository does not include a complete set of ready-to-run checkpoints or a pinned environment.
