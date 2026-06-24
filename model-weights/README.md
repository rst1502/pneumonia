# Trained model weights

Place a trained checkpoint here named `resnet50_se_best.pt` to switch the
backend out of demo mode.

The checkpoint must be a PyTorch `state_dict` matching the
`ResNet50SEModel` class defined in `backend/app/model.py` — i.e. produced
by training that exact architecture (ResNet50 backbone + SE blocks after
every residual block + Dropout/Linear/Sigmoid head over the 14 ChestX-ray8
labels), for example via the `Trainer` class in `section38_experiments.py`
saving to `<output_dir>/resnet50_se_best.pt`.

If this file is absent, the backend runs with an ImageNet-pretrained
backbone and a randomly-initialised head ("demo mode"), and the API/UI
will clearly flag predictions as non-diagnostic.
