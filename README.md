# COREcover

Code and per-mission results for *COREcover: Latent Correlation-Guided Recovery
for Robotic Vehicles under Heterogeneous Sensor Attacks*.

Reference implementation of the three stages.

## Install

```bash
pip install -r requirements.txt
```

NumPy and SciPy, Python 3.8 or later. The modules do not import `carla`.
Reproducing the driving experiments needs CARLA 0.9.15.

## Contents

```
src/corecover/detection.py        KLE-PCC-EWMA detector and detector bank
src/corecover/vehicle_model.py    process and measurement models
src/corecover/rmhe.py             moving-horizon estimation, sparse attack terms
src/corecover/sparse_jacobian.py  least-squares wrapper with a sparsity pattern
src/corecover/recovery.py         handover, pure pursuit, longitudinal PID
```

| file | rows | contents |
| --- | --- | --- |
| `T1_mission_manifest_seed.csv` | 900 | mission set: seed, spawn, speed, duration, attack type, onset, channels, magnitude |
| `T2_corecover_per_mission.csv` | 900 | COREcover per mission: alarm row, detection delay, reconstruction error, deviation at handover, max deviation, collisions |
| `T3_delorean_per_mission.csv` | 887 | comparison arm per mission: deviation at handover, matched baseline row, along-track lag, mission delay |

`alarm_member` in T2 records the detector configuration used for that mission.
Missions in T2 whose `detection_verdict` is not `detected` have no recovery
phase, which is why T3 has fewer rows.

## Citation

```bibtex
@article{corecover,
  title   = {COREcover: Latent Correlation-Guided Recovery for Robotic
             Vehicles under Heterogeneous Sensor Attacks},
  author  = {},
  journal = {},
  year    = {}
}
```

## License

Not yet licensed.
