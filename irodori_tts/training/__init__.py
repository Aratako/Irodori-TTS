"""Training of Irodori-TTS, as run by ``train.py``.

``train.py`` wires these modules together in the order a run goes through them:

- :mod:`.cli`: command line, YAML config and resume checkpoint -> :class:`.cli.RunConfig`
- :mod:`.config_checks`: values derived from the mode, and validation of the result
- :mod:`.distributed`: DDP process setup and metric reduction
- :mod:`.text_assets`: tokenizer and text backbone description
- :mod:`.data`: datasets, samplers, loaders and their resumable position
- :mod:`.checkpoint_init`: the starting weights of a run
- :mod:`.freezing`: which parameters each train mode updates
- :mod:`.model_setup`: model, MeanFlow teacher, LoRA, Speaker Inversion, optimizer, resume
- :mod:`.condition_dropout`: per-row choice and dropout of the conditions
- :mod:`.losses`, :mod:`.duration_metrics`: objectives and Duration Predictor metrics
- :mod:`.step`: the forward pass and loss of one batch, shared by training and validation
- :mod:`.validation`: the validation pass
- :mod:`.checkpoints`: checkpoint files, their names and retention
- :mod:`.reporting`: log lines and Weights & Biases metrics
- :mod:`.loop`: the training loop
"""
