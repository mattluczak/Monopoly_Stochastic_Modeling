# Monopoly stochastic modeling project: final computational workflow

## Files

- `monopoly_final.py`: complete Phase 1–6 computational implementation, based on the supplied Phase 4 Python file. The report and presentation still need to be written after experiments.
- `monopoly.csv`: original board dataset, beside the Python script.
- `submit_job_final.sh`: Grid Engine job script; queue and GPU requests are supplied at submission. It uses the original Python module and `$HOME/.venvs/ml-research` environment.
- `.gitignore`: prevents accidental commits of result folders, checkpoints and logs.
- `monopoly_final_limitations.txt`: cumulative limitations and final experimental design qualifications.

The script defaults to `train-test` for safe local IDE execution. The CRC job script explicitly sets the run mode. The three production modes are `benchmark`, `research`, and `aggregate`. Original Phase 4 modes are retained; do not use `full` for the five production runs.

## Production defaults

- 10,000 training games per network; potential-based reward, scale 0.1, gamma 1.
- Three Reserve Bots during training; legal action masks and Phase 4 Double DQN architecture unchanged.
- 200 common-seed validation games every 500 training games; earliest checkpoint wins validation ties.
- 2,000 independent final evaluation games per matchup, five matchups per model.
- Save checkpoint every 100 training games; default does not save replay. On interruption, resume the same configuration and folder; buffer refills before optimization resumes. Evaluation is restarted if interrupted.
- Model initialization seeds 42–46; nonoverlapping training seed ranges starting at 1,000,000,000, 1,010,000,000, etc. Shared validation and evaluation seeds are deliberately distinct from training. Different policies may consume RNG draws differently.
- Benchmark: 16,000 Diehard-selection games, 10,000 all-four games, 40,000 individual focal-versus-Reserve games, plus 10,000 all-Reserve games for a designated rotating seat. Total 76,000 fixed-strategy games once, plus the original movement validation and optional MDP smoke test.
- All five final networks evaluated against 3 Reserve Bots, and each named strategy with 2 Reserve Bots. Both learner and challenger seats rotate across 12 ordered seat pairs for named matchups. Final selected model uses `dqn_best.pt`; `dqn_final.pt` is also retained.
- All results report wins divided by all games, including unresolved games as non-wins. Reserve wins in direct matchups are aggregated over the two Reserve seats. No reshaping or learning occurs in evaluation.

## Local Git and GitHub setup

Create an empty repository (no initial README, license, or .gitignore) on GitHub. In the existing local project folder, copy the supplied files, ensuring `.gitignore` exists. Use Git Bash or a normal terminal with Git installed. Replace `YOUR_USERNAME` and `YOUR_REPOSITORY` with the actual repository URL.

```bash
git init
git status
git add monopoly_final.py monopoly.csv submit_job_final.sh README_FINAL.md monopoly_final_limitations.txt .gitignore
git commit -m "Finalize Monopoly simulation and DQN experiments"
git branch -M main
git remote -v
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
git push -u origin main
```

If origin already exists, verify it; only use `git remote set-url origin ...` if you actually intend to replace that remote. Authenticate to GitHub using a credential manager, GitHub CLI, or SSH as appropriate. Do not commit credentials or tokens. A private repository is appropriate for a not-yet-submitted academic project. For a repo initialized with a README, clone it and copy the project files into that clone instead of force pushing.

## CRC setup and submission

From the CRC login node:

```bash
cd ~
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
cd YOUR_REPOSITORY
mkdir -p ~/benchmark_output ~/model_output_{1..5} ~/combined_results
```

For a private repo, authenticate (an SSH remote is often convenient). On subsequent revisions run `git pull --ff-only` before submitting new jobs. Do not edit or pull the repository while experiments from that version are running; jobs execute the script in the submitted working directory. If you need another version concurrently, clone it separately.

Check dependencies in the environment. On CRC login nodes GPU detection is expected to be false; check CUDA on a GPU compute node instead.

```bash
module load python
source ~/.venvs/ml-research/bin/activate
python -c 'import numpy, matplotlib, torch; print(torch.__version__)'
```

Optional first short GPU smoke test, in a separate folder:

```bash
mkdir -p ~/model_output_test
qsub -q gpu -l gpu_card=1 -N monopoly_test -o "$HOME/model_output_test" -e "$HOME/model_output_test" submit_job_final.sh monopoly_final.py model_output_test train-test
```

The script keeps Python stdout/stderr inside the selected folder. `-o` and `-e` also direct Grid Engine's own wrapper logs there. Add `-M YOUR_NETID@nd.edu` to qsub if you want explicit email notifications; `-m abe` is in the script.

### Stage 1: benchmarks, CPU only

```bash
qsub -q long -N monopoly_benchmark -o "$HOME/benchmark_output" -e "$HOME/benchmark_output" submit_job_final.sh monopoly_final.py benchmark_output benchmark
```

Check `qstat` and the job log. After this job completes, ensure `~/benchmark_output/COMPLETED.json` exists. Benchmark outputs are read-only inputs for the training jobs. Do not modify them during the study.

### Stage 2: five independent GPU research jobs

```bash
for i in 1 2 3 4 5; do
    folder="model_output_$i"
    seed=$((41+i))
    qsub -q gpu -l gpu_card=1 -N "monopoly_$i" -o "$HOME/$folder" -e "$HOME/$folder" submit_job_final.sh monopoly_final.py "$folder" research "$seed"
done
```

The same file is launched as five separate processes. No copying or communication is necessary. Grid Engine may queue some jobs if resources are unavailable. Each gets a distinct seed and output root. Monitor:

```bash
qstat
ls ~/model_output_1
# Replace JOB_ID with the actual scheduler job number.
tail -f ~/model_output_1/job_JOB_ID.out
```

If an interrupted research job has a latest checkpoint, resubmit using the SAME seed, folder, and original planned training configuration, adding `--resume` (example for model 3):

```bash
qsub -q gpu -l gpu_card=1 -N monopoly_3_resume -o "$HOME/model_output_3" -e "$HOME/model_output_3" submit_job_final.sh monopoly_final.py model_output_3 research 44 --resume
```

If no checkpoint exists, use a clean new experiment folder or remove only the incomplete artifacts after inspecting them. The code refuses fresh training over an existing checkpoint and refuses overwriting completed production folders. If you change rewards or the planned number of games, start a new experiment rather than resuming the old schedule. When starting a new five-model study, use a different family of folders, and set `MONOPOLY_MODEL_DIRS` for aggregation (colon-separated absolute paths on Linux). You can change `DQN_TRAIN_GAMES`, `DQN_EVAL_GAMES`, `DQN_REWARD_MODE` and other parameters in the central settings for a fresh study.

### Stage 3: aggregate, CPU only

After all five `COMPLETED.json` files exist, submit:

```bash
qsub -q long -N monopoly_aggregate -o "$HOME/combined_results" -e "$HOME/combined_results" submit_job_final.sh monopoly_final.py combined_results aggregate
```

Optionally submit aggregation with `-hold_jid JOB1,JOB2,JOB3,JOB4,JOB5` using the actual numeric job IDs. The scheduler's dependency does not prove success: Python checks the manifests and required files. If a job fails, aggregation refuses to produce a combined result. Resume the failed model and resubmit aggregation after it succeeds. `MONOPOLY_BENCHMARK_DIR` can point to another completed compatible benchmark; `MONOPOLY_MODEL_DIRS` can specify a different set of five model folders. If using qsub `-v`, pass the variable through explicitly.

## Outputs

```
~/benchmark_output/
    results/                     # mathematical, financial, strategy and literature CSVs
    figures/                     # original Phase 4 benchmark figures
    COMPLETED.json
    job_*.out, job_*.err
~/model_output_1/ ... ~/model_output_5/
    neural/                      # training/evaluation CSVs, plots, .pt checkpoints
        dqn_training.csv
        dqn_validation.csv
        dqn_training_summary.csv
        dqn_best.pt
        dqn_final.pt
        dqn_latest.pt
        final_matchups.csv
        dqn_evaluation_1_* ... dqn_evaluation_5_*
    COMPLETED.json
    job_*.out, job_*.err
~/combined_results/
    results/
        final_summary.txt
        strategy_comparison.csv
        model_comparison.csv
        individual_models.csv
        training_models.csv
        validation_curves.csv
        combined_actions.csv
        combined_financial.csv
        theory_vs_learned.csv
    figures/
        strategy_comparison.png
        direct_matchups.png
        validation_curves.png
        combined_purchase.png
        combined_jail.png
        theory_vs_learned.png
    COMPLETED.json
```

Completion manifests record settings, dataset and source fingerprints, seed ranges, and hashes of key outputs. They are written only when the required production stages finish. Diagnostic plots are not all individually hashed. The aggregation reports per-model Wilson intervals, between-model SD, and a conditional shared-seed cluster SE (not a pooled IID interval or complete training-uncertainty estimate). Comparisons use all five models, not a winner selected on test results.

## Test scope and limitations

All production results remain to be generated. A small CPU integration test verifies the full benchmark → five research jobs → aggregate pipeline; it is not a scientific performance test. The default 10,000-game runs and CRC CUDA execution have not been tested here. The CRC GPU documentation lists a four-day general-access GPU runtime limit; actual resource availability and site configuration should be checked. The code logs observed training throughput rather than assuming a runtime in advance.
