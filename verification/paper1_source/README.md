# Recovered original low-dimensional verification source

The Python modules in this directory are byte-for-byte copies of the
recovered `boundary_space_time` project (also present under
`legacy/boundary_space_time` in `Paper1_Benchmark.zip`). Only the core,
tests and experiments 1–4 relevant to this manuscript have been included.
No numerical code was modified.

From the repository root, install the dependencies and run:

```powershell
python -m pip install -r requirements.txt
python -m pip install -r verification/paper1_source/requirements.txt
python replay_paper1.py
python verify_paper1_replay.py
```

The default full run replays the original boundary lifting, continuous
stability, fixed-space sampling, coupled refinement, polynomial refinement
and PHS comparison studies. Outputs are written under
`reproduction/paper1/`. The historical reference records in
`verification/paper1_verification/` are left unchanged.
For a reduced functional test, use `python replay_paper1.py --profile quick`.
The quick profile does not reproduce the reported full-study parameters.
