# Learned critic over harness variants

```json
{
 "run": "r3-vertex-3p8flash",
 "conditions": [
  "B1",
  "H0",
  "H1",
  "H2",
  "H3",
  "H4",
  "B2",
  "B3",
  "DISCARD"
 ],
 "models": {
  "variant": {
   "condition_mean_spearman": 0.9874,
   "task_condition_rank_spearman_mean": 0.2346,
   "predicted_condition_means": {
    "B1": 0.727,
    "H0": 0.755,
    "H1": 0.7566,
    "H2": 0.7634,
    "H3": 0.8063,
    "H4": 0.7402,
    "B2": 0.8054,
    "B3": 0.5025,
    "DISCARD": 0.7403
   },
   "observed_condition_means": {
    "B1": 0.7267,
    "H0": 0.7567,
    "H1": 0.7567,
    "H2": 0.7633,
    "H3": 0.8067,
    "H4": 0.74,
    "B2": 0.8067,
    "B3": 0.5,
    "DISCARD": 0.74
   },
   "critic_selected_realized_pass": 0.77,
   "oracle_per_task_pass": 0.8967,
   "always_H3": 0.8067,
   "always_H0": 0.7567,
   "selected_counts": {
    "B1": 0,
    "H0": 0,
    "H1": 0,
    "H2": 0,
    "H3": 60,
    "H4": 0,
    "B2": 40,
    "B3": 0,
    "DISCARD": 0
   }
  },
  "task": {
   "condition_mean_spearman": 0.9874,
   "task_condition_rank_spearman_mean": 0.255,
   "predicted_condition_means": {
    "B1": 0.7076,
    "H0": 0.7261,
    "H1": 0.7267,
    "H2": 0.733,
    "H3": 0.763,
    "H4": 0.715,
    "B2": 0.7614,
    "B3": 0.5239,
    "DISCARD": 0.716
   },
   "observed_condition_means": {
    "B1": 0.7267,
    "H0": 0.7567,
    "H1": 0.7567,
    "H2": 0.7633,
    "H3": 0.8067,
    "H4": 0.74,
    "B2": 0.8067,
    "B3": 0.5,
    "DISCARD": 0.74
   },
   "critic_selected_realized_pass": 0.78,
   "oracle_per_task_pass": 0.8967,
   "always_H3": 0.8067,
   "always_H0": 0.7567,
   "selected_counts": {
    "B1": 21,
    "H0": 4,
    "H1": 0,
    "H2": 1,
    "H3": 47,
    "H4": 0,
    "B2": 27,
    "B3": 0,
    "DISCARD": 0
   }
  },
  "full": {
   "condition_mean_spearman": 0.9874,
   "task_condition_rank_spearman_mean": 0.255,
   "predicted_condition_means": {
    "B1": 0.7076,
    "H0": 0.7261,
    "H1": 0.7267,
    "H2": 0.733,
    "H3": 0.763,
    "H4": 0.715,
    "B2": 0.7614,
    "B3": 0.5239,
    "DISCARD": 0.716
   },
   "observed_condition_means": {
    "B1": 0.7267,
    "H0": 0.7567,
    "H1": 0.7567,
    "H2": 0.7633,
    "H3": 0.8067,
    "H4": 0.74,
    "B2": 0.8067,
    "B3": 0.5,
    "DISCARD": 0.74
   },
   "critic_selected_realized_pass": 0.78,
   "oracle_per_task_pass": 0.8967,
   "always_H3": 0.8067,
   "always_H0": 0.7567,
   "selected_counts": {
    "B1": 21,
    "H0": 4,
    "H1": 0,
    "H2": 1,
    "H3": 47,
    "H4": 0,
    "B2": 27,
    "B3": 0,
    "DISCARD": 0
   }
  }
 }
}
```
