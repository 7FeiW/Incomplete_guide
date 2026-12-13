# Configuration Files

Configuration files track experiment parameters separately from source code.
Keeping parameters out of code makes runs easier to modify, share, and
reproduce without editing source files.

## What Belongs in a Configuration File

In general, store experiment parameters that may change in configuration files. Common
examples include:

- **Paths to input and output files:** Locations for datasets, model
  checkpoints, logs, and results, so you can adjust file locations across
  environments.
- **Experiment metadata:** Experiment name, description, random seed for
  reproducibility, and version information for code or data.
- **Model parameters:** Architecture details and hyperparameters such as
  learning rate, batch size, number of epochs, dropout rates, and optimizer
  choices.
- **Data parameters:** Data splits, preprocessing options, augmentation
  settings, and sample sizes that vary between runs.
- **Training and evaluation settings:** Training schedules, early stopping
  criteria, metric names, and evaluation intervals.
- **Environment and hardware settings:** GPU/CPU usage flags, number of workers
  or threads, and other execution settings.
- **Debugging and logging options:** Verbosity level, log file paths, and
  whether to save intermediate results.
- **Random seeds and reproducibility controls:** Seed values and determinism
  flags so experiments can be repeated reliably.
- **External service credentials (if necessary):** References to secrets (such
  as API keys or database credentials) stored securely outside version-controlled
  config files.
- **Configuration for experiment variants:** Overrides or extensions to a base
  configuration for different experimental setups or environments.
- **Validation and type checking:** Schema or validation rules so configs are
  checked before experiments run.
- **Documentation or comments within configs:** Inline notes (especially in
  YAML) that clarify what each parameter controls.
- **Version and dependency information:** Code versions, dataset versions, or
  library dependencies recorded for reproducibility.
- **Feature toggles or optional modules:** Flags to turn parts of the code or
  model on or off.

## Configuration File Formats

Two common text formats for configuration files are JSON and YAML.

### JSON Example

```json
{
  "experiment": {
    "name": "baseline_model_test",
    "seed": 42
  },
  "data": {
    "train_path": "data/train.csv",
    "val_path": "data/validate.csv",
    "batch_size": 64,
    "shuffle": true
  },
  "model": {
    "type": "resnet50",
    "dropout": 0.5
  },
  "training": {
    "epochs": 100,
    "learning_rate": 0.001,
    "optimizer": "adam"
  }
}
```

JSON is a widely used format with built-in support in Python. It does not
support comments, which can reduce readability for manual editing, but its
syntax is predictable to parse.

### YAML Example

```yaml
experiment:
  name: baseline_model_test
  seed: 42

data:
  train_path: data/train.csv
  val_path: data/validate.csv
  batch_size: 64
  shuffle: true

model:
  type: resnet50
  dropout: 0.5

training:
  epochs: 100
  learning_rate: 0.001
  optimizer: adam
```

YAML uses indentation to structure data, which makes it easier to read and edit
by hand. It also supports comments (using `#`) for documenting parameters
directly.

## Load and Validate Configurations

### Load JSON and YAML Files

Python includes `json` in the standard library; loading YAML files requires a
third-party package such as PyYAML. The example below uses PyYAML and reads
`config.json` and `config.yaml` from the current working directory. Save the
examples above under those names before running it.

```python
import json
import yaml

def load_json_config(path):
    with open(path, 'r') as f:
        config = json.load(f)
    return config

def load_yaml_config(path):
    with open(path, 'r') as f:
        config = yaml.safe_load(f)
    return config


# Usage example:
json_config = load_json_config('config.json')
yaml_config = load_yaml_config('config.yaml')

print("JSON Config:", json_config)
print("YAML Config:", yaml_config)
```

### Validate JSON and YAML Files

<!-- TODO: Add a complete, runnable schema-validation example. -->

### Use a Base Configuration for Default Values

A base configuration file stores default values shared across experiments,
which reduces duplication and keeps setups consistent. Individual runs then
override only the parameters that change.

1. Create a base configuration file, such as `config-defaults.yaml`:

   ```yaml
   experiment:
     name: default_experiment
     seed: 12345

   data:
     train_path: data/train.csv
     val_path: data/val.csv
     batch_size: 64
     shuffle: true

   model:
     type: resnet50
     dropout: 0.5

   training:
     epochs: 50
     learning_rate: 0.001
     optimizer: adam

   logging:
     verbosity: info
     save_checkpoints: true
     checkpoint_dir: checkpoints/
   ```

2. Create an experiment-specific override, such as `config-exp-1.yaml`:

   ```yaml
   experiment:
     name: experiment1

   training:
     epochs: 100
     learning_rate: 0.0005
   ```

3. Load and merge the base configuration and overrides in Python. You can use
   PyYAML with a recursive merge helper, or libraries such as `deepmerge`,
   OmegaConf, or Hydra that support config composition and overrides:

   ```python
   import yaml
   from copy import deepcopy

   def merge_dicts(base, override):
       """Recursively merge two dictionaries, with override taking precedence."""
       result = deepcopy(base)
       for k, v in override.items():
           if k in result and isinstance(result[k], dict) and isinstance(v, dict):
               result[k] = merge_dicts(result[k], v)
           else:
               result[k] = v
       return result

   # Load defaults
   with open('config-defaults.yaml', 'r') as f:
       defaults = yaml.safe_load(f)

   # Load experiment-specific overrides
   with open('config-exp-1.yaml', 'r') as f:
       overrides = yaml.safe_load(f)

   # Merge configs
   merged_config = merge_dicts(defaults, overrides)

   print("Merged Config:")
   print(merged_config)
   ```

## What to Ask an LLM Agent

Avoid: "Fix my configuration."

Ask instead:

```text
Inspect the configuration schema, loading code, defaults, overrides, command
line interface, and one representative configuration file. Report parameters
that are hard-coded, undocumented, unvalidated, or likely to make a run
irreproducible. Identify precedence rules and any ambiguity between defaults and
overrides. Propose a minimal plan with example validation cases. Do not change
values, rewrite configuration files, or start runs until I approve the plan.
```

