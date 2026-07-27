# This is the source code of an undergraduate thesis project

## File Structure
（datasets name is replaced by XXX）

#### /data/XXX
Stores the datasets. our datasets are available on [Google Drive](https://drive.google.com/drive/folders/1JG2fxjSSM6RSyB3nDeoexiLk4M5LXZdX?usp=sharing)

#### /config
Stores the configuration files for each dataset, named as XXX.conf

#### /garage/XXX
Stores the model checkpoint (.pth files).

The directory `/garage/XXX/perma` stores the manually transferred pretrained weights.

#### /img/XXX
Stores training loss and prediction results.

This directory contains `loss.csv`, the original and predicted values at 3, 6, and 12 prediction steps, as well as the corresponding visualization plots.

#### /lib
Stores utility functions, including data preprocessing functions, loss functions, and other auxiliary modules.

#### /log
Stores log files. Each dataset has a corresponding log file named XXX.log.

#### /model
Stores model classes and training scripts, including:

- `my_model.py`: Single-scenario forecasting model.
- `model_lora.py`: Cross-city generalization model.

- `main.py`: Main function for single-scenario forecasting.
- `pretrain.py`: Pretraining function for cross-city forecasting.
- `fine_train.py`: Generalization function for cross-city forecasting.

---

## Training

All commands should be executed in the `/model` directory.

Assume the dataset name is `XXX`, the GPU index is `N`, and the random seed is `SEED`.

### Single-scenario forecasting
```bash
python main.py -g cuda:N -d XXX -s SEED
```

### Single-scenario forecasting(test only)
Given the checkpoint path `PATH`

```bash
python main.py -g cuda:N -d XXX --test_only -p PATH
```

### Cross-city pretraining
```bash
python pretrain.py -g cuda:N -s SEED
```

### Cross-city generalization
Given the pretrained checkpoint path `PATH`

```bash
python fine_train.py -g cuda:N -d XXX -s SEED -p PATH
```





