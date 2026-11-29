"""Optional configured decay modules for adaptive weights and biases.

Select a concrete decay_config on the parameter owner. Model packages expose
the same classes through their decay-option flags and pass in rate and warmup.
Omitting the config leaves the base parameter at full scale.

The config class fixes the formula. Rebuild the module to change it.
Active state dictionaries address the counters under _decay_policy.
The old policy class, flat fields, and disabled checkpoint buffers were removed.
"""
